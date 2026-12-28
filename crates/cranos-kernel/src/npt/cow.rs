use alloc::string::String;
use core::sync::atomic::{AtomicU64, Ordering, fence};

use cranos_runtime::kernel_lib_npt_pass2_hotpath::{
    fmt_npt_cow_frame_align_err, fmt_npt_untracked_table_page_err,
};
use cranos_runtime::npt_plan::{PAGE_2M, PAGE_4K};
use cranos_runtime::page_change;
use cranos_runtime::page_copies::{PAGES, PageCopies, PageSet, Step};

use super::construct::NptTable;
use super::pages::{
    NO_MEMORY, NPT_ADDR_MASK, NPT_DIRTY, NPT_PRESENT, NPT_PS_HUGE, NPT_TABLE_FLAGS, copy_page,
};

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
                self.others_leave();
                self.copy_piece(piece, gpa, alloc_frame, flush_tlb)
            }
            Step::Copy(pages) => {
                self.others_leave();
                self.copy_some(piece, gpa, pages, alloc_frame, true)?;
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
                core::ptr::copy_nonoverlapping(
                    src_hpa as *const u8,
                    to as *mut u8,
                    PAGE_2M as usize,
                );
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

    fn copy_some(
        &mut self,
        piece: usize,
        gpa: u64,
        pages: impl ExactSizeIterator<Item = usize>,
        alloc_frame: impl FnOnce() -> Option<u64>,
        do_fence: bool,
    ) -> Result<(), String> {
        const NO_TABLE: &str = "internal NPT error: no table of the copies";
        let start = gpa & !(PAGE_2M - 1);
        // The steps that can fail come first.
        let pd = self.ensure_pd_pa(start, None)?;
        let pt_pa = self.ensure_pt_pa(pd, ((gpa >> 21) & 511) as usize, None)?;
        let mut took_frame = false;
        let counted = || alloc_frame().inspect(|_| took_frame = true);
        let has_place = self
            .small
            .as_mut()
            .ok_or(NO_TABLE)?
            .reserve(pages.len(), counted);
        self.copy_frames += u64::from(took_frame);
        if !has_place || !(self.mem_table.is_split(piece) || self.mem_table.split_chunk(piece)) {
            return Err(String::from(NO_MEMORY));
        }
        let small = self.small.as_mut().ok_or(NO_TABLE)?;
        let pt = self
            .pages
            .get_mut(&pt_pa)
            .ok_or_else(|| fmt_npt_untracked_table_page_err(pt_pa))?;
        let mem_table = &self.mem_table;
        for page in pages {
            let to = small
                .take(piece, page)
                .ok_or_else(|| String::from(NO_MEMORY))?;
            copy_page(mem_table, piece, page, to)?;
            let entry = (to & NPT_ADDR_MASK) | NPT_TABLE_FLAGS;
            pt.0[page] = entry;
            mem_table.set_page_hpa(piece, page, to);
        }
        if do_fence {
            fence(Ordering::SeqCst);
        }
        self.cow_faults += 1;
        Ok(())
    }

    /// Copies pages before the first step of the guest, see [`cranos_runtime::page_copies::StartPages`].
    /// Without enough memory the rest stays shared, and the container copies it at its first write.
    pub fn copy_before_start(
        &mut self,
        known: &PageSet,
        mut alloc_frame: impl FnMut() -> Option<u64>,
    ) {
        let mut copied_any = false;
        for (piece, pages) in known.pieces() {
            let gpa = self.piece_gpa(piece);
            if self.small.is_none() || !self.is_cow_gpa(gpa) {
                continue;
            }
            let done = if pages.len() > PageCopies::MANY {
                self.copy_piece(piece, gpa, &mut alloc_frame, || {})
                    .map(|_| ())
            } else {
                copied_any = true;
                self.copy_some(piece, gpa, pages.into_iter(), &mut alloc_frame, false)
            };
            if done.is_err() {
                break;
            }
        }
        if copied_any {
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
        let entry = |table: u64, at: usize| {
            // SAFETY: the page lives as long as `self`. The processor of the guest can write into it.
            self.pages
                .get(&table)
                .map_or(0, |table| unsafe { core::ptr::read_volatile(&table.0[at]) })
        };
        let in_directory = |piece: usize| {
            let gpa = self.piece_gpa(piece);
            self.lookup_pd_pa(gpa)
                .map_or(0, |pd| entry(pd, ((gpa >> 21) & 511) as usize))
        };
        for (piece, pages) in parts.pieces() {
            let table = in_directory(piece) & NPT_ADDR_MASK;
            let Some(pt) = self.pages.get(&table) else {
                continue;
            };
            for page in pages
                .into_iter()
                .filter(|&page| unsafe { core::ptr::read_volatile(&pt.0[page]) } & NPT_DIRTY != 0)
            {
                changed.insert(piece, page);
            }
        }
        for &piece in whole
            .iter()
            .filter(|&&piece| in_directory(piece) & NPT_DIRTY != 0)
        {
            changed.insert_piece(piece);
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
        self.others_leave();
        unsafe {
            core::ptr::copy_nonoverlapping(
                src_hpa as *const u8,
                dst_hpa as *mut u8,
                PAGE_2M as usize,
            );
        }
        self.commit_cow_frame(gpa, dst_hpa, flush_tlb)
    }
}
