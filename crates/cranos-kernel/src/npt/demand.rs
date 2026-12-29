use alloc::string::String;
use core::sync::atomic::{Ordering, fence};

use cranos_runtime::guest_memory::HIGH_RAM_GPA_BASE;
use cranos_runtime::kernel_lib_npt_pass2_hotpath::fmt_npt_sparse_frame_align_err;
use cranos_runtime::npt_plan::{PAGE_2M, PAGE_4K};
use cranos_runtime::page_copies::PAGES;

use super::construct::NptTable;
use super::pages::{NPT_ADDR_MASK, NPT_PRESENT, NPT_PS_HUGE, NPT_TABLE_FLAGS, zero_page_2m};

impl NptTable {
    /// Reclaims one 2 MiB demand-paged guest RAM chunk (e.g. reported free by `virtio-balloon`):
    /// clears its 2 MiB NPT leaf, clears its demand bitmap bit, issues a full memory fence, and
    /// invokes `flush_tlb` so any future guest touch cleanly re-faults a freshly zeroed chunk.
    /// Returns the reclaimed host physical address `Some(hpa)` when a mapped chunk was unmapped.
    pub fn reclaim_demand_chunk(
        &mut self,
        chunk_gpa: u64,
        mut flush_tlb: impl FnMut(),
    ) -> Option<u64> {
        if !chunk_gpa.is_multiple_of(PAGE_2M) {
            return None;
        }
        let off = self.ram.gpa_to_offset(chunk_gpa, PAGE_2M as usize)?;
        let chunk_idx = off >> 21;
        {
            let bitmap = self.demand.as_ref()?;
            if !bitmap.is_chunk_mapped(chunk_idx) {
                return None;
            }
        }
        let pd_pa = self.lookup_pd_pa(chunk_gpa)?;
        let i2 = ((chunk_gpa >> 21) & 0x1FF) as usize;
        let old = self.pages.get(&pd_pa)?.0[i2];
        if (old & NPT_PRESENT) == 0 || (old & NPT_PS_HUGE) == 0 {
            return None;
        }
        if let Some(pd) = self.pages.get_mut(&pd_pa) {
            pd.0[i2] = 0;
        }
        if let Some(ref bitmap) = self.demand {
            bitmap.clear_chunk_mapped(chunk_idx);
        }
        // Order demand clear before CoW clear so lock-free readers checking CoW then demand
        // never observe `(cow=0, demand=1)` across a concurrent balloon reclaim.
        fence(Ordering::SeqCst);
        let was_cow = self
            .cow_shared
            .as_ref()
            .is_some_and(|cbm| chunk_idx < cbm.chunk_count && cbm.is_chunk_mapped(chunk_idx));
        if was_cow && let Some(ref cbm) = self.cow_shared {
            cbm.clear_chunk_mapped(chunk_idx);
        }
        let hpa = if self.mem_table.is_sparse() {
            self.mem_table.clear_chunk_hpa(chunk_idx)
        } else {
            old & 0x000F_FFFF_FFE0_0000
        };
        fence(Ordering::SeqCst);
        flush_tlb();
        // Never recycle an immutable shared snapshot frame into FramePool on balloon reclaim!
        (!was_cow && hpa != 0).then_some(hpa)
    }

    /// Installs an already-zeroed private sparse 2 MiB frame `chunk_hpa` for the unmapped
    /// demand-RAM chunk containing `gpa`. Returns `Ok(true)` if installed, or `Ok(false)` if
    /// another vCPU already populated the chunk (caller must free `chunk_hpa`).
    pub fn commit_demand_frame(&mut self, gpa: u64, chunk_hpa: u64) -> Result<bool, String> {
        let Some(off) = self.ram.gpa_to_offset(gpa, 1) else {
            return Ok(false);
        };
        let chunk_idx = off >> 21;
        match self.demand.as_ref() {
            None => return Ok(false),
            Some(bitmap) if bitmap.is_chunk_mapped(chunk_idx) => return Ok(false),
            Some(_) => {}
        }
        if !self.mem_table.is_sparse() {
            return Err(String::from(
                "commit_demand_frame requires sparse GuestMemTable",
            ));
        }
        if !chunk_hpa.is_multiple_of(PAGE_2M) {
            return Err(fmt_npt_sparse_frame_align_err(chunk_hpa));
        }
        let chunk_gpa = gpa & !(PAGE_2M - 1);
        let entry = (chunk_hpa & NPT_ADDR_MASK) | NPT_TABLE_FLAGS | NPT_PS_HUGE;
        self.ensure_pd_pa(chunk_gpa, None)?;
        // The guest can use the piece as soon as it has an entry. The devices of CranOS then need the place.
        self.mem_table.set_chunk_hpa(chunk_idx, chunk_hpa);
        self.install_2m_leaf(chunk_gpa, entry, None)?;
        fence(Ordering::SeqCst);
        if let Some(ref bitmap) = self.demand {
            bitmap.mark_chunk_mapped(chunk_idx);
        }
        self.demand_faults = self.demand_faults.saturating_add(1);
        Ok(true)
    }

    /// Lazily maps the 2 MiB guest RAM chunk containing `gpa`, skipping `zero_page_2m` when
    /// `alloc_frame` returns `(hpa, true)` from the pre-zeroed pool.
    pub fn fault_demand_ram_with_zeroed(
        &mut self,
        gpa: u64,
        alloc_frame: impl FnOnce() -> Option<(u64, bool)>,
    ) -> Result<bool, String> {
        let Some(off) = self.ram.gpa_to_offset(gpa, 1) else {
            return Ok(false);
        };
        let chunk_idx = off >> 21;
        match self.demand.as_ref() {
            None => return Ok(false),
            Some(bitmap) if bitmap.is_chunk_mapped(chunk_idx) => return Ok(true),
            Some(_) => {}
        }
        let chunk_gpa = gpa & !(PAGE_2M - 1);
        let (chunk_hpa, already_zeroed) = if let Some(base) = self.mem_table.linear_base() {
            (base + (chunk_idx as u64) * PAGE_2M, false)
        } else {
            let (hpa, zeroed) = alloc_frame().ok_or_else(|| {
                String::from("out of physical 2 MiB frames for guest demand fault")
            })?;
            if !hpa.is_multiple_of(PAGE_2M) {
                return Err(fmt_npt_sparse_frame_align_err(hpa));
            }
            (hpa, zeroed)
        };
        if !already_zeroed {
            unsafe {
                zero_page_2m(chunk_hpa);
            }
        }
        if self.mem_table.is_sparse() {
            self.mem_table.set_chunk_hpa(chunk_idx, chunk_hpa);
        }
        let entry = (chunk_hpa & NPT_ADDR_MASK) | NPT_TABLE_FLAGS | NPT_PS_HUGE;
        self.install_2m_leaf(chunk_gpa, entry, None)?;
        fence(Ordering::SeqCst);
        if let Some(ref bitmap) = self.demand {
            bitmap.mark_chunk_mapped(chunk_idx);
        }
        self.demand_faults = self.demand_faults.saturating_add(1);
        Ok(true)
    }

    /// Lazily zeroes and maps the 2 MiB guest RAM chunk containing `gpa`, calling `alloc_frame`
    /// when this NPT uses sparse non-contiguous 2 MiB physical backing.
    pub fn fault_demand_ram_with(
        &mut self,
        gpa: u64,
        alloc_frame: impl FnOnce() -> Option<u64>,
    ) -> Result<bool, String> {
        self.fault_demand_ram_with_zeroed(gpa, || alloc_frame().map(|hpa| (hpa, false)))
    }

    /// Ensures every 2 MiB guest RAM chunk overlapping `[gpa, gpa + len)` is allocated, zeroed,
    /// and mapped before a host DMA write touches that physical memory, preferring pre-zeroed
    /// frames from `alloc_zeroed`.
    pub fn ensure_ram_range_mapped_with_zeroed(
        &mut self,
        gpa: u64,
        len: usize,
        mut alloc_zeroed: impl FnMut() -> Option<(u64, bool)>,
    ) -> Result<(), String> {
        if len == 0 {
            return Ok(());
        }
        if self
            .demand
            .as_ref()
            .is_none_or(|bitmap| bitmap.is_range_mapped(gpa, len))
        {
            return Ok(());
        }
        let Some(start_off) = self.ram.gpa_to_offset(gpa, len) else {
            return Ok(());
        };
        let first = start_off >> 21;
        let last = (start_off + len - 1) >> 21;
        let low_chunks = (self.ram.low_bytes() / PAGE_2M) as usize;
        for chunk in first..=last {
            let chunk_gpa = if chunk < low_chunks {
                (chunk as u64) * PAGE_2M
            } else {
                HIGH_RAM_GPA_BASE + ((chunk - low_chunks) as u64) * PAGE_2M
            };
            let _ = self.fault_demand_ram_with_zeroed(chunk_gpa, &mut alloc_zeroed)?;
        }
        Ok(())
    }

    /// Ensures every 2 MiB guest RAM chunk overlapping `[gpa, gpa + len)` is allocated, zeroed,
    /// and mapped before a host DMA write touches that physical memory.
    pub fn ensure_ram_range_mapped_with(
        &mut self,
        gpa: u64,
        len: usize,
        mut alloc_frame: impl FnMut() -> Option<u64>,
    ) -> Result<(), String> {
        self.ensure_ram_range_mapped_with_zeroed(gpa, len, || alloc_frame().map(|hpa| (hpa, false)))
    }

    fn ensure_ram_range_writable_inner(
        &mut self,
        gpa: u64,
        len: usize,
        mut alloc_frame: impl FnMut(bool) -> Option<(u64, bool)>,
        mut flush_tlb: impl FnMut(),
    ) -> Result<(), String> {
        if len == 0 {
            return Ok(());
        }
        if self
            .demand
            .as_ref()
            .is_none_or(|bitmap| bitmap.is_range_mapped(gpa, len))
            && self
                .cow_shared
                .as_ref()
                .is_none_or(|cbm| !cbm.any_in_range_mapped(gpa, len))
        {
            return Ok(());
        }
        let Some(start_off) = self.ram.gpa_to_offset(gpa, len) else {
            return Ok(());
        };
        let first = start_off >> 21;
        let last = (start_off + len - 1) >> 21;
        let low_chunks = (self.ram.low_bytes() / PAGE_2M) as usize;
        for chunk in first..=last {
            let chunk_gpa = if chunk < low_chunks {
                (chunk as u64) * PAGE_2M
            } else {
                HIGH_RAM_GPA_BASE + ((chunk - low_chunks) as u64) * PAGE_2M
            };
            if self
                .demand
                .as_ref()
                .is_some_and(|bitmap| !bitmap.is_chunk_mapped(chunk))
            {
                let _ = self.fault_demand_ram_with_zeroed(chunk_gpa, || alloc_frame(true))?;
            }
            if self
                .cow_shared
                .as_ref()
                .is_some_and(|cbm| cbm.is_chunk_mapped(chunk))
            {
                if self.small.is_none() {
                    let _ = self.fault_cow_write_with(
                        chunk_gpa,
                        || alloc_frame(false).map(|(hpa, _)| hpa),
                        &mut flush_tlb,
                    )?;
                    continue;
                }
                let begin = start_off.max(chunk << 21) >> 12;
                let end = (start_off + len - 1).min((chunk << 21) + PAGE_2M as usize - 1) >> 12;
                for page in begin..=end {
                    let page_gpa = chunk_gpa + (page % PAGES) as u64 * PAGE_4K;
                    let private = self
                        .small
                        .as_ref()
                        .is_some_and(|small| small.is_private(chunk, page % PAGES));
                    if !private && self.is_cow_gpa(page_gpa) {
                        let _ = self.copy_pages(
                            page_gpa,
                            || alloc_frame(false).map(|(hpa, _)| hpa),
                            &mut flush_tlb,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Ensures every 2 MiB guest RAM chunk overlapping `[gpa, gpa + len)` is both mapped and
    /// **private writable**, drawing demand pages from `alloc_zeroed` and CoW overwrite targets
    /// from `alloc_dirty`.
    pub fn ensure_ram_range_writable_with_zeroed(
        &mut self,
        gpa: u64,
        len: usize,
        mut alloc_zeroed: impl FnMut() -> Option<(u64, bool)>,
        mut alloc_dirty: impl FnMut() -> Option<u64>,
        flush_tlb: impl FnMut(),
    ) -> Result<(), String> {
        self.ensure_ram_range_writable_inner(
            gpa,
            len,
            |want_zeroed| {
                if want_zeroed {
                    alloc_zeroed()
                } else {
                    alloc_dirty().map(|hpa| (hpa, false))
                }
            },
            flush_tlb,
        )
    }

    /// Ensures every 2 MiB guest RAM chunk overlapping `[gpa, gpa + len)` is both mapped and
    /// **private writable** (privatizing any read-only CoW snapshot chunk first) before a host
    /// DMA or hypercall writes into guest memory.
    pub fn ensure_ram_range_writable_with(
        &mut self,
        gpa: u64,
        len: usize,
        mut alloc_frame: impl FnMut() -> Option<u64>,
        flush_tlb: impl FnMut(),
    ) -> Result<(), String> {
        self.ensure_ram_range_writable_inner(
            gpa,
            len,
            |_| alloc_frame().map(|hpa| (hpa, false)),
            flush_tlb,
        )
    }
}
