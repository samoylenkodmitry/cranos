use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_lib_npt_pass2_hotpath::{
    fmt_npt_unexpected_1g_leaf_err, fmt_npt_untracked_table_page_err,
};
use cranos_runtime::npt_plan::{PAGE_2M, PAGE_4K};

use super::construct::NptTable;
use super::pages::{
    MAX_CANONICAL_GPA, NPT_ADDR_MASK, NPT_PRESENT, NPT_PS_HUGE, NPT_TABLE_FLAGS, NPT_USER,
    NPT_WRITABLE, NptPage, alloc_zeroed_page,
};

impl NptTable {
    fn alloc_child_page(&mut self, pool: Option<&mut Vec<Box<NptPage>>>) -> Result<u64, String> {
        let page = match pool.and_then(Vec::pop) {
            Some(p) => p,
            None => alloc_zeroed_page()?,
        };
        let pa = (&*page as *const NptPage) as u64;
        self.pages.insert(pa, page);
        Ok(pa)
    }

    pub(super) fn take_out(&mut self, pa: u64) {
        self.old_pages.extend(self.pages.remove(&pa));
    }

    pub(super) fn page_mut(&mut self, pa: u64) -> Result<&mut [u64; 512], String> {
        self.pages
            .get_mut(&pa)
            .map(|p| &mut p.0)
            .ok_or_else(|| fmt_npt_untracked_table_page_err(pa))
    }

    pub(super) fn ensure_pd_pa(
        &mut self,
        gpa: u64,
        mut pool: Option<&mut Vec<Box<NptPage>>>,
    ) -> Result<u64, String> {
        let i4 = ((gpa >> 39) & 0x1FF) as usize;
        let i3 = ((gpa >> 30) & 0x1FF) as usize;

        let pdpt_pa = if (self.pml4.0[i4] & NPT_PRESENT) != 0 {
            self.pml4.0[i4] & NPT_ADDR_MASK
        } else {
            let pa = self.alloc_child_page(pool.as_deref_mut())?;
            self.pml4.0[i4] = pa | NPT_TABLE_FLAGS;
            pa
        };

        let pdpt_entry = self.page_mut(pdpt_pa)?[i3];
        if (pdpt_entry & NPT_PRESENT) != 0 {
            if (pdpt_entry & NPT_PS_HUGE) != 0 {
                return Err(fmt_npt_unexpected_1g_leaf_err(gpa));
            }
            Ok(pdpt_entry & NPT_ADDR_MASK)
        } else {
            let pa = self.alloc_child_page(pool)?;
            self.page_mut(pdpt_pa)?[i3] = pa | NPT_TABLE_FLAGS;
            Ok(pa)
        }
    }

    /// Resolve a dynamic guest mapping without ever dereferencing a guest
    /// address. The caller must separately verify the active allocation grant.
    pub fn dynamic_hpa(&self, gpa: u64) -> Option<u64> {
        if gpa >= MAX_CANONICAL_GPA || self.ram.overlaps_guest_ram(&(gpa..gpa.saturating_add(1))) {
            return None;
        }
        let pd = self.pages.get(&self.lookup_pd_pa(gpa)?)?;
        let entry = pd.0[((gpa >> 21) & 511) as usize];
        if entry & NPT_PRESENT == 0 {
            return None;
        }
        if entry & NPT_PS_HUGE != 0 {
            return Some((entry & NPT_ADDR_MASK & !(PAGE_2M - 1)) | (gpa & (PAGE_2M - 1)));
        }
        let pt = self.pages.get(&(entry & NPT_ADDR_MASK))?;
        let leaf = pt.0[((gpa >> 12) & 511) as usize];
        (leaf & NPT_PRESENT != 0).then_some((leaf & NPT_ADDR_MASK) | (gpa & (PAGE_4K - 1)))
    }

    pub(super) fn lookup_pd_pa(&self, gpa: u64) -> Option<u64> {
        let i4 = ((gpa >> 39) & 0x1FF) as usize;
        let i3 = ((gpa >> 30) & 0x1FF) as usize;
        let e4 = self.pml4.0[i4];
        if (e4 & NPT_PRESENT) == 0 {
            return None;
        }
        let pdpt = self.pages.get(&(e4 & NPT_ADDR_MASK))?;
        let e3 = pdpt.0[i3];
        if (e3 & NPT_PRESENT) == 0 || (e3 & NPT_PS_HUGE) != 0 {
            return None;
        }
        Some(e3 & NPT_ADDR_MASK)
    }

    pub(super) fn ensure_pt_pa(
        &mut self,
        pd_pa: u64,
        i2: usize,
        pool: Option<&mut Vec<Box<NptPage>>>,
    ) -> Result<u64, String> {
        let pde = self.page_mut(pd_pa)?[i2];
        if (pde & NPT_PRESENT) != 0 && (pde & NPT_PS_HUGE) == 0 {
            return Ok(pde & NPT_ADDR_MASK);
        }
        let pt_pa = self.alloc_child_page(pool)?;
        if (pde & NPT_PRESENT) != 0 && (pde & NPT_PS_HUGE) != 0 {
            // Split existing 2 MiB leaf PDE into 512 identical 4 KiB PTEs.
            // PWT (bit 3) and PCD (bit 4) occupy the same positions in 2 MiB and 4 KiB entries;
            // translate PDE PAT (bit 12) -> PTE PAT (bit 7) if present.
            let base_hpa = pde & 0x000F_FFFF_FFE0_0000;
            let mut flags_4k = pde & (NPT_PRESENT | NPT_WRITABLE | NPT_USER | (1 << 3) | (1 << 4));
            if (pde & (1 << 12)) != 0 {
                flags_4k |= 1 << 7;
            }
            let pt = self.page_mut(pt_pa)?;
            for (slot, entry) in pt.iter_mut().enumerate() {
                *entry = (base_hpa + (slot as u64) * PAGE_4K) | flags_4k;
            }
        }
        self.page_mut(pd_pa)?[i2] = pt_pa | NPT_TABLE_FLAGS;
        Ok(pt_pa)
    }

    pub(super) fn install_2m_leaf(
        &mut self,
        gpa: u64,
        leaf_entry: u64,
        pool: Option<&mut Vec<Box<NptPage>>>,
    ) -> Result<(), String> {
        let pd_pa = self.ensure_pd_pa(gpa, pool)?;
        let i2 = ((gpa >> 21) & 0x1FF) as usize;
        let slot = &mut self.page_mut(pd_pa)?[i2];
        let old = *slot;
        *slot = leaf_entry;
        if (old & NPT_PRESENT) != 0 && (old & NPT_PS_HUGE) == 0 {
            self.take_out(old & NPT_ADDR_MASK);
        }
        Ok(())
    }

    pub(super) fn prune_empty_ancestors(&mut self, gpa: u64) {
        let i4 = ((gpa >> 39) & 0x1FF) as usize;
        let i3 = ((gpa >> 30) & 0x1FF) as usize;
        let e4 = self.pml4.0[i4];
        if (e4 & NPT_PRESENT) == 0 {
            return;
        }
        let pdpt_pa = e4 & NPT_ADDR_MASK;
        let Some(e3) = self.pages.get(&pdpt_pa).map(|p| p.0[i3]) else {
            return;
        };
        if (e3 & NPT_PRESENT) == 0 || (e3 & NPT_PS_HUGE) != 0 {
            return;
        }
        let pd_pa = e3 & NPT_ADDR_MASK;
        if self.demand.is_some() {
            let gib_base = gpa & !((1u64 << 30) - 1);
            if self
                .ram
                .overlaps_guest_ram(&(gib_base..gib_base + (1u64 << 30)))
            {
                return;
            }
        }
        let pd_empty = self
            .pages
            .get(&pd_pa)
            .is_some_and(|pd| pd.0.iter().all(|&e| (e & NPT_PRESENT) == 0));
        if !pd_empty {
            return;
        }
        if let Some(pdpt) = self.pages.get_mut(&pdpt_pa) {
            pdpt.0[i3] = 0;
        }
        self.take_out(pd_pa);
        let pdpt_empty = self
            .pages
            .get(&pdpt_pa)
            .is_some_and(|pdpt| pdpt.0.iter().all(|&e| (e & NPT_PRESENT) == 0));
        if pdpt_empty {
            self.pml4.0[i4] = 0;
            self.take_out(pdpt_pa);
        }
    }
}
