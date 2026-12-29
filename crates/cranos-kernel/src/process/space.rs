use cranos_runtime::kernel_net_process_hotpath::{check_dynamic_map_budget, compute_pte_indices};

use super::pages::{MASK, NX, PAGE, PRESENT, PagePool, Pages, TABLE, USER, WRITE, current_root};

pub(super) struct Region {
    pub(super) va: u64,
    pub(super) writable: bool,
    pub(super) dynamic: bool,
    pub(super) pages: Pages,
}

pub(crate) struct Space {
    pool: PagePool,
    root: Pages,
    directory: Pages,
    pds: Vec<Pages>,
    tables: Vec<Pages>,
    pub(super) regions: Vec<Region>,
    region_bytes: usize,
}

impl Space {
    #[inline]
    pub(crate) fn root_cr3(&self) -> u64 {
        self.root.address as u64
    }

    #[inline]
    pub(crate) fn pool(&self) -> PagePool {
        self.pool
    }

    pub(crate) fn new() -> Result<Self, String> {
        Self::new_in(PagePool::User)
    }

    pub(crate) fn new_core_service() -> Result<Self, String> {
        Self::new_in(PagePool::CoreService)
    }

    fn new_in(pool: PagePool) -> Result<Self, String> {
        let mut root = Pages::new_in(PAGE, pool)?;
        let mut directory = Pages::new_in(PAGE, pool)?;
        let pd0 = Pages::new_in(PAGE, pool)?;
        // Share supervisor mappings only. The process cannot address the
        // bootstrap sandbox or any other process.
        let host = (current_root() & MASK) as *const u64;
        for (i, entry) in root.page().iter_mut().enumerate() {
            *entry = unsafe { host.add(i).read_volatile() } & !USER;
        }
        root.page()[1] = directory.address as u64 | TABLE;
        directory.page()[0] = pd0.address as u64 | TABLE;
        Ok(Self {
            pool,
            root,
            directory,
            pds: alloc::vec![pd0],
            tables: Vec::with_capacity(4),
            regions: Vec::with_capacity(8),
            region_bytes: 0,
        })
    }

    pub(crate) fn root_address(&self) -> usize {
        self.root.address
    }

    fn pte_slot(&mut self, va: u64, allocate: bool) -> Result<Option<*mut u64>, String> {
        let Some(indices) = compute_pte_indices(va) else {
            return Err("outside application region".into());
        };
        let pdpt_idx = indices.pdpt_idx;
        let pd_idx = indices.pd_idx;
        let pt_idx = indices.pt_idx;
        let pd_entry = &mut self.directory.page()[pdpt_idx];
        if *pd_entry == 0 {
            if !allocate {
                return Ok(None);
            }
            let pd = Pages::new_in(PAGE, self.pool)?;
            *pd_entry = pd.address as u64 | TABLE;
            self.pds.push(pd);
        }
        // Only this root's private page directories are reachable through directory.
        let pd_link = unsafe { &mut *((*pd_entry & MASK) as *mut u64).add(pd_idx) };
        if *pd_link == 0 {
            if !allocate {
                return Ok(None);
            }
            let table = Pages::new_in(PAGE, self.pool)?;
            *pd_link = table.address as u64 | TABLE;
            self.tables.push(table);
        }
        let pt_slot = unsafe { ((*pd_link & MASK) as *mut u64).add(pt_idx) };
        Ok(Some(pt_slot))
    }

    pub(crate) fn map(&mut self, va: u64, len: usize, flags: u64) -> Result<usize, String> {
        self.map_inner(va, len, flags, false)
    }

    fn map_inner(
        &mut self,
        va: u64,
        len: usize,
        flags: u64,
        dynamic: bool,
    ) -> Result<usize, String> {
        if !va.is_multiple_of(PAGE as u64) || len == 0 {
            return Err("invalid mapping alignment or length".into());
        }
        let region = Pages::new_in(len, self.pool)?;
        // Validate the entire range is free before installing any PTEs so partial failures never leak mappings.
        for offset in (0..region.len).step_by(PAGE) {
            let page_va = va
                .checked_add(offset as u64)
                .ok_or_else(|| String::from("application address overflow"))?;
            if let Some(slot) = self.pte_slot(page_va, false)?
                && unsafe { *slot } != 0
            {
                return Err("duplicate application mapping".into());
            }
        }
        for offset in (0..region.len).step_by(PAGE) {
            let page_va = va + offset as u64;
            let slot = match self.pte_slot(page_va, true) {
                Ok(Some(slot)) => slot,
                err => {
                    // Roll back any PTEs already installed for this region before dropping `region`.
                    for undo in (0..offset).step_by(PAGE) {
                        if let Ok(Some(prev)) = self.pte_slot(va + undo as u64, false) {
                            unsafe {
                                *prev = 0;
                            }
                        }
                    }
                    return Err(err
                        .err()
                        .unwrap_or_else(|| String::from("allocated PTE slot")));
                }
            };
            unsafe {
                *slot = (region.address + offset) as u64 | flags | PRESENT | USER;
            }
        }
        let region_len = region.len;
        self.regions.push(Region {
            va,
            writable: flags & WRITE != 0,
            dynamic,
            pages: region,
        });
        self.region_bytes += region_len;
        Ok(self.regions.len() - 1)
    }

    pub(crate) fn region_bytes_mut(&mut self, index: usize) -> &mut [u8] {
        self.regions[index].pages.bytes()
    }

    pub(crate) fn map_dynamic(
        &mut self,
        va: u64,
        pages: usize,
        memory_limit: usize,
    ) -> Result<(), String> {
        let len = check_dynamic_map_budget(self.bytes(), pages, PAGE, memory_limit)?;
        self.map_inner(va, len, WRITE | NX, true)?;
        Ok(())
    }

    pub(crate) fn unmap_dynamic(&mut self, va: u64, pages: usize) -> Result<(), ()> {
        let len = pages.checked_mul(PAGE).filter(|&n| n > 0).ok_or(())?;
        let Some(pos) = self
            .regions
            .iter()
            .position(|r| r.dynamic && r.va == va && r.pages.len == len)
        else {
            return Err(());
        };
        for offset in (0..len).step_by(PAGE) {
            if let Ok(Some(slot)) = self.pte_slot(va + offset as u64, false) {
                unsafe {
                    *slot = 0;
                }
            }
        }
        self.regions.swap_remove(pos);
        self.region_bytes = self.region_bytes.saturating_sub(len);
        Ok(())
    }

    pub(crate) fn bytes(&self) -> usize {
        (self.tables.len() + self.pds.len() + 2) * PAGE + self.region_bytes
    }
}
