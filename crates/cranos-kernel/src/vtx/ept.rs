use crate::{mem, ring0};
use alloc::alloc::{Layout, alloc_zeroed, dealloc};
use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::ops::Range;
use core::sync::atomic::{AtomicU64, Ordering, fence};
use cranos_runtime::npt_plan::{PAGE_2M, PAGE_4K};
use cranos_runtime::vtx_ept::{
    EPT_ACCESSED_BIT, EPT_ADDR_MASK_2M, EPT_ADDR_MASK_4K, EPT_DIRTY_BIT, EPT_PRESENT_MASK,
    EPT_PS_2M_BIT, EPTP_ENABLE_AD_BITS, EptDirtySummary, EptMemoryType, EptPageSize,
    EptPermissions, EptPlan, EptRangeRequest, EptSpan, VTX_PROBE_RAM_BYTES, VmxCapabilities,
    VtxLinuxBootPlan, build_eptp, encode_ept_table_entry, ept_entry_is_accessed,
    ept_entry_is_dirty, ept_entry_make_read_only, split_ept_2m_leaf_into_4k,
};
use cranos_runtime::vtx_pci_smp_linux::{VTX_PCIE_ECAM_BASE, VtxAcpiTables};
use cranos_runtime::vtx_smp_huge::{EPT_4K_PER_2M, VtxEptHugepageStats};

use super::vmx_ops::{
    AlignedPage4K, InveptKind, MAX_EPT_TABLE_PAGES, alloc_zeroed_page_4k, invept,
};

// ============================================================================
// Owned 4-Level Intel EPT Page Table with RAII Teardown
// ============================================================================

/// Owned 4-level Intel EPT paging hierarchy supporting mixed 2 MiB and 4 KiB leaf mappings.
///
/// Every dynamically allocated PML4/PDPT/PD/PT 4 KiB page is owned by this struct and
/// automatically freed when dropped (after the caller exits VMX / invalidates EPT).
#[allow(dead_code)]
pub struct EptTable {
    pub(super) pml4: Box<AlignedPage4K>,
    pub(super) pages: BTreeMap<u64, Box<AlignedPage4K>>,
    pub(super) eptp: u64,
    pub(super) allow_2m: bool,
    pub(super) allow_execute_only: bool,
    pub(super) ad_supported: bool,
    pub(super) invept_single_context: bool,
    pub(super) invept_all_context: bool,
    pub(super) lazy_splits_2m_to_4k: usize,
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

    /// Walks all active EPT leaves, atomically clears Accessed/Dirty flags, collects dirty GPAs,
    /// and optionally issues single-context `INVEPT` when dirty pages were cleared.
    pub fn harvest_dirty_pages(&mut self, flush_invept: bool) -> Result<EptDirtySummary, String> {
        let mut summary = EptDirtySummary::default();
        let mut pdpts = Vec::new();
        for pml4_idx in 0..512usize {
            let pml4e = self.pml4.0[pml4_idx];
            if (pml4e & EPT_PRESENT_MASK) != 0 {
                pdpts.push(((pml4_idx as u64) << 39, pml4e & EPT_ADDR_MASK_4K));
            }
        }

        let mut pds = Vec::new();
        for (pml4_base, pdpt_pa) in pdpts {
            if let Some(pdpt) = self.pages.get(&pdpt_pa) {
                for pdpt_idx in 0..512usize {
                    let pdpte = pdpt.0[pdpt_idx];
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
                for pd_idx in 0..512usize {
                    let raw = pd.0[pd_idx];
                    if (raw & EPT_PRESENT_MASK) == 0 {
                        continue;
                    }
                    let entry_gpa = pd_base | ((pd_idx as u64) << 21);
                    if (raw & EPT_PS_2M_BIT) != 0 {
                        let prev = unsafe {
                            AtomicU64::from_ptr(&mut pd.0[pd_idx] as *mut u64)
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
                for pt_idx in 0..512usize {
                    let raw = pt.0[pt_idx];
                    if (raw & EPT_PRESENT_MASK) == 0 {
                        continue;
                    }
                    let prev = unsafe {
                        AtomicU64::from_ptr(&mut pt.0[pt_idx] as *mut u64)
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

    /// Total number of owned 4 KiB EPT paging-structure pages (including PML4).
    pub fn table_page_count(&self) -> usize {
        1 + self.pages.len()
    }

    /// Walks the active 4-level EPT hierarchy and returns exact 2 MiB hugepage, split-PT, and
    /// 4 KiB leaf statistics for `ram_bytes` guest RAM with `cow_4k_pages` private CoW copies.
    pub fn hugepage_stats(&self, ram_bytes: u64, cow_4k_pages: usize) -> VtxEptHugepageStats {
        let mut huge_2m_leaves = 0usize;
        let mut split_pt_pages = 0usize;
        for pml4_idx in 0..512usize {
            let pml4e = self.pml4.0[pml4_idx];
            if (pml4e & EPT_PRESENT_MASK) == 0 {
                continue;
            }
            let pdpt_pa = pml4e & EPT_ADDR_MASK_4K;
            let Some(pdpt) = self.pages.get(&pdpt_pa) else {
                continue;
            };
            for pdpt_idx in 0..512usize {
                let pdpte = pdpt.0[pdpt_idx];
                if (pdpte & EPT_PRESENT_MASK) == 0 {
                    continue;
                }
                let pd_pa = pdpte & EPT_ADDR_MASK_4K;
                let Some(pd) = self.pages.get(&pd_pa) else {
                    continue;
                };
                for pd_idx in 0..512usize {
                    let pde = pd.0[pd_idx];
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

    pub(super) fn alloc_child_table(&mut self) -> Result<u64, String> {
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

    pub(super) fn read_entry(&self, table_pa: u64, idx: usize) -> u64 {
        if table_pa == self.root_pa() {
            self.pml4.0[idx]
        } else {
            self.pages.get(&table_pa).map_or(0, |p| p.0[idx])
        }
    }

    pub(super) fn write_entry(&mut self, table_pa: u64, idx: usize, val: u64) {
        if table_pa == self.root_pa() {
            self.pml4.0[idx] = val;
        } else if let Some(page) = self.pages.get_mut(&table_pa) {
            page.0[idx] = val;
        }
    }

    pub(super) fn find_pd_slot(&self, gpa: u64) -> Option<(u64, usize)> {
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

    pub(super) fn ensure_pd_slot(&mut self, gpa: u64) -> Result<(u64, usize), String> {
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

    pub(super) fn split_2m_leaf(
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

    pub(super) fn install_2m_leaf(&mut self, gpa: u64, entry: u64) -> Result<(), String> {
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

    pub(super) fn install_4k_leaf(&mut self, gpa: u64, entry: u64) -> Result<(), String> {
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

impl Drop for EptTable {
    fn drop(&mut self) {
        self.pml4.0.fill(0);
        self.pages.clear();
        fence(Ordering::SeqCst);
    }
}

pub(super) struct GuestRam2M {
    pub(super) ptr: *mut u8,
    pub(super) layout: Layout,
}

impl GuestRam2M {
    pub(super) fn new() -> Result<Self, String> {
        let layout = Layout::from_size_align(VTX_PROBE_RAM_BYTES, PAGE_2M as usize)
            .map_err(|_| String::from("invalid 2 MiB guest RAM layout"))?;
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err(String::from(
                "out of memory allocating 2 MiB VT-x guest RAM",
            ));
        }
        let pa = ptr as u64;
        if !pa.is_multiple_of(PAGE_2M) || (pa & !EPT_ADDR_MASK_2M) != 0 {
            unsafe { dealloc(ptr, layout) };
            return Err(format!(
                "VT-x guest RAM {pa:#x} is not a valid 2 MiB-aligned 52-bit physical address"
            ));
        }
        Ok(Self { ptr, layout })
    }

    pub(super) fn phys_addr(&self) -> u64 {
        self.ptr as u64
    }

    pub(super) fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.ptr, VTX_PROBE_RAM_BYTES) }
    }
}

impl Drop for GuestRam2M {
    fn drop(&mut self) {
        unsafe { dealloc(self.ptr, self.layout) };
    }
}

pub(super) struct VmArenaGuard {
    pub(super) base_hpa: u64,
    pub(super) size_bytes: usize,
    pub(super) lease: cranos_runtime::frame_pool::ContiguousLease,
}

impl VmArenaGuard {
    pub(super) fn acquire(size_bytes: usize) -> Result<Self, String> {
        let (base_hpa, lease) =
            mem::acquire_vm_arena(size_bytes).map_err(|err| format!("VM arena alloc: {err}"))?;
        Ok(Self {
            base_hpa,
            size_bytes,
            lease,
        })
    }

    pub(super) fn phys_addr(&self) -> u64 {
        self.base_hpa
    }

    pub(super) fn as_slice(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.base_hpa as *const u8, self.size_bytes) }
    }

    pub(super) fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.base_hpa as *mut u8, self.size_bytes) }
    }
}

impl Drop for VmArenaGuard {
    fn drop(&mut self) {
        let _ = mem::release_vm_arena(self.lease);
    }
}

pub(super) enum GuestRamBacking {
    #[expect(
        dead_code,
        reason = "RAII guard retaining 2 MiB probe RAM until VtxVcpu drops"
    )]
    Owned2M(GuestRam2M),
    #[expect(
        dead_code,
        reason = "RAII guard releasing VM arena lease when VtxVcpu drops"
    )]
    Arena(VmArenaGuard),
    ExternalBorrowed,
}

pub(super) struct SparseVmFramesGuard {
    pub(super) vm_id: cranos_runtime::frame_pool::SparseVmId,
    pub(super) frames: Vec<Option<u64>>,
}

impl SparseVmFramesGuard {
    pub(super) fn acquire(chunk_count: usize) -> Result<Self, String> {
        let vm_id = mem::next_sparse_vm_id();
        let mut guard = Self {
            vm_id,
            frames: Vec::with_capacity(chunk_count),
        };
        for idx in 0..chunk_count {
            let Some(hpa) = mem::alloc_sparse_guest_frame(vm_id) else {
                return Err(format!(
                    "failed allocating sparse 2 MiB frame {idx}/{chunk_count}"
                ));
            };
            unsafe {
                core::ptr::write_bytes(hpa as *mut u8, 0, PAGE_2M as usize);
            }
            guard.frames.push(Some(hpa));
        }
        Ok(guard)
    }

    pub(super) fn total_bytes(&self) -> u64 {
        (self.frames.len() as u64) * PAGE_2M
    }

    pub(super) fn build_ept_ranges(&self) -> Vec<EptRangeRequest> {
        let mut ranges = Vec::with_capacity(self.frames.len());
        for (idx, hpa_opt) in self.frames.iter().enumerate() {
            if let Some(hpa) = *hpa_opt {
                ranges.push(EptRangeRequest {
                    guest_gpa: (idx as u64) * PAGE_2M,
                    host_hpa: hpa,
                    size: PAGE_2M,
                    memory_type: EptMemoryType::WriteBack,
                    permissions: EptPermissions::RWX,
                    ignore_pat: false,
                });
            }
        }
        ranges
    }

    pub(super) fn read_gpa(&self, gpa: u64, dst: &mut [u8]) -> bool {
        let mut done = 0usize;
        while done < dst.len() {
            let Some(cur) = gpa.checked_add(done as u64) else {
                return false;
            };
            let chunk = (cur / PAGE_2M) as usize;
            let Some(Some(hpa)) = self.frames.get(chunk) else {
                return false;
            };
            let off = (cur & (PAGE_2M - 1)) as usize;
            let take = (dst.len() - done).min((PAGE_2M as usize) - off);
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (*hpa as *const u8).add(off),
                    dst.as_mut_ptr().add(done),
                    take,
                );
            }
            done += take;
        }
        true
    }

    pub(super) fn write_gpa(&self, gpa: u64, src: &[u8]) -> bool {
        let mut done = 0usize;
        while done < src.len() {
            let Some(cur) = gpa.checked_add(done as u64) else {
                return false;
            };
            let chunk = (cur / PAGE_2M) as usize;
            let Some(Some(hpa)) = self.frames.get(chunk) else {
                return false;
            };
            let off = (cur & (PAGE_2M - 1)) as usize;
            let take = (src.len() - done).min((PAGE_2M as usize) - off);
            unsafe {
                core::ptr::copy_nonoverlapping(
                    src.as_ptr().add(done),
                    (*hpa as *mut u8).add(off),
                    take,
                );
            }
            done += take;
        }
        true
    }

    pub(super) fn free_chunk_2m(&mut self, chunk_idx: usize) -> bool {
        let Some(slot) = self.frames.get_mut(chunk_idx) else {
            return false;
        };
        let Some(hpa) = slot.take() else {
            return false;
        };
        mem::free_sparse_guest_frame(self.vm_id, hpa)
    }

    pub(super) fn restore_chunk_2m(&mut self, chunk_idx: usize) -> Option<u64> {
        let slot = self.frames.get_mut(chunk_idx)?;
        if let Some(existing) = *slot {
            return Some(existing);
        }
        let hpa = mem::alloc_sparse_guest_frame(self.vm_id)?;
        unsafe {
            core::ptr::write_bytes(hpa as *mut u8, 0, PAGE_2M as usize);
        }
        *slot = Some(hpa);
        Some(hpa)
    }

    pub(super) fn translate_gva(&self, cr3: u64, gva: u64) -> Option<u64> {
        let read_u64 = |pa: u64| -> Option<u64> {
            let mut b = [0u8; 8];
            self.read_gpa(pa, &mut b).then(|| u64::from_le_bytes(b))
        };
        let pml4_pa = cr3 & 0x000F_FFFF_FFFF_F000;
        let pml4e = read_u64(pml4_pa + (((gva >> 39) & 0x1FF) * 8))?;
        if (pml4e & 1) == 0 {
            return None;
        }
        let pdpt_pa = pml4e & 0x000F_FFFF_FFFF_F000;
        let pdpte = read_u64(pdpt_pa + (((gva >> 30) & 0x1FF) * 8))?;
        if (pdpte & 1) == 0 {
            return None;
        }
        if (pdpte & 0x80) != 0 {
            return Some((pdpte & 0x000F_FFFF_C000_0000) | (gva & 0x3FFF_FFFF));
        }
        let pd_pa = pdpte & 0x000F_FFFF_FFFF_F000;
        let pde = read_u64(pd_pa + (((gva >> 21) & 0x1FF) * 8))?;
        if (pde & 1) == 0 {
            return None;
        }
        if (pde & 0x80) != 0 {
            return Some((pde & 0x000F_FFFF_FFE0_0000) | (gva & 0x1F_FFFF));
        }
        let pt_pa = pde & 0x000F_FFFF_FFFF_F000;
        let pte = read_u64(pt_pa + (((gva >> 12) & 0x1FF) * 8))?;
        if (pte & 1) == 0 {
            return None;
        }
        Some((pte & 0x000F_FFFF_FFFF_F000) | (gva & 0xFFF))
    }

    pub(super) fn read_gva_slice(&self, cr3: u64, gva: u64, dst: &mut [u8]) -> usize {
        let mut done = 0usize;
        while done < dst.len() {
            let Some(cur_gva) = gva.checked_add(done as u64) else {
                break;
            };
            let Some(gpa) = self.translate_gva(cr3, cur_gva) else {
                break;
            };
            let page_rem = (PAGE_4K as usize) - ((cur_gva as usize) & ((PAGE_4K as usize) - 1));
            let take = (dst.len() - done).min(page_rem);
            if !self.read_gpa(gpa, &mut dst[done..done + take]) {
                break;
            }
            done += take;
        }
        done
    }
}

impl Drop for SparseVmFramesGuard {
    fn drop(&mut self) {
        let _ = mem::release_all_sparse_guest_frames(self.vm_id);
        self.frames.clear();
    }
}

pub(super) fn populate_linux_plan_into_sparse(
    plan: &VtxLinuxBootPlan,
    bzimage: &[u8],
    initrd: &[u8],
    cmdline: &str,
    sparse: &SparseVmFramesGuard,
    vcpu_count: usize,
) -> Result<(), String> {
    let write_u64 = |gpa: u64, val: u64| sparse.write_gpa(gpa, &val.to_le_bytes());
    let write_u32 = |gpa: u64, val: u32| sparse.write_gpa(gpa, &val.to_le_bytes());
    let write_u16 = |gpa: u64, val: u16| sparse.write_gpa(gpa, &val.to_le_bytes());

    // 4-level guest identity page tables mapping [0, 4 GiB) via 2 MiB leaf PDEs.
    write_u64(plan.pml4_gpa, plan.pdpt_gpa | 0x3);
    for gib in 0u64..4 {
        let pd_gpa = plan.pd_base_gpa + gib * PAGE_4K;
        write_u64(plan.pdpt_gpa + gib * 8, pd_gpa | 0x3);
        for pde_idx in 0u64..512 {
            let phys = (gib << 30) | (pde_idx << 21);
            write_u64(pd_gpa + pde_idx * 8, phys | 0x83);
        }
    }

    // 64-bit guest GDT: Null, Code64 (0x08), Data64 (0x10), Busy TSS (0x18..0x20).
    let tss_limit = 0x67u64;
    let tss_low = (tss_limit & 0xFFFF)
        | ((plan.tss_gpa & 0x00FF_FFFF) << 16)
        | (0x8Bu64 << 40)
        | (((tss_limit >> 16) & 0xF) << 48)
        | (((plan.tss_gpa >> 24) & 0xFF) << 56);
    let tss_high = plan.tss_gpa >> 32;
    write_u64(plan.gdt_gpa, 0);
    write_u64(plan.gdt_gpa + 8, 0x00AF_9B00_0000_FFFF);
    write_u64(plan.gdt_gpa + 16, 0x00CF_9300_0000_FFFF);
    write_u64(plan.gdt_gpa + 24, tss_low);
    write_u64(plan.gdt_gpa + 32, tss_high);
    write_u16(plan.tss_gpa + 102, 0x0068);

    // Linux `boot_params` zero-page.
    let bp = plan.boot_params_gpa;
    sparse.write_gpa(bp + 0x1F1, &bzimage[0x1F1..plan.hdr_copy_end]);
    sparse.write_gpa(bp + 0x210, &[0xFF]);
    let mut lf = [0u8; 1];
    sparse.read_gpa(bp + 0x211, &mut lf);
    sparse.write_gpa(bp + 0x211, &[lf[0] | 0x80]);
    write_u16(bp + 0x224, 0xFE00);
    write_u32(bp + 0x228, plan.cmdline_gpa as u32);
    sparse.write_gpa(bp + 0x1E8, &[plan.e820.len() as u8]);
    for (i, entry) in plan.e820.iter().enumerate() {
        let off = bp + 0x2D0 + (i as u64) * 20;
        write_u64(off, entry.addr);
        write_u64(off + 8, entry.size);
        write_u32(off + 16, entry.kind);
    }

    // Command line, kernel payload, initrd.
    sparse.write_gpa(plan.cmdline_gpa, cmdline.as_bytes());
    sparse.write_gpa(plan.cmdline_gpa + cmdline.len() as u64, &[0]);
    if !sparse.write_gpa(
        plan.kernel_load_gpa,
        &bzimage[plan.payload_offset..plan.payload_offset + plan.payload_len],
    ) {
        return Err(String::from("failed writing Linux payload to sparse RAM"));
    }
    if let Some(initrd_gpa) = plan.initrd_gpa {
        if !sparse.write_gpa(initrd_gpa, initrd) {
            return Err(String::from("failed writing initrd to sparse RAM"));
        }
        write_u32(bp + 0x218, initrd_gpa as u32);
        write_u32(bp + 0x21C, initrd.len() as u32);
        write_u32(bp + 0x0C0, (initrd_gpa >> 32) as u32);
        write_u32(bp + 0x0C4, (initrd.len() as u64 >> 32) as u32);
    }

    // Place Intel MP 1.4 tables at 0x000F_0000 so Linux CONFIG_X86_MPPARSE discovers all vCPUs!
    let leaf1 = ring0::cpuid_read(1, 0);
    let mp = cranos_runtime::mp_table::build_mp_tables(vcpu_count, leaf1.0, leaf1.3 | (1 << 9))
        .map_err(|err| format!("build_mp_tables failed: {err}"))?;
    sparse.write_gpa(cranos_runtime::mp_table::MP_FP_GPA, &mp.floating_pointer);
    sparse.write_gpa(cranos_runtime::mp_table::MP_CFG_GPA, &mp.config_table);

    // Place ACPI 2.0 RSDP/XSDT/FADT/MADT/MCFG at 0x000E_0000 for UEFI/PCIe readiness!
    let acpi = VtxAcpiTables::build(vcpu_count as u8, VTX_PCIE_ECAM_BASE)
        .ok_or_else(|| String::from("VtxAcpiTables::build failed"))?;
    if !acpi.write_to_guest(|gpa, src| sparse.write_gpa(gpa, src)) {
        return Err(String::from("failed writing ACPI 2.0 tables to sparse RAM"));
    }
    Ok(())
}
