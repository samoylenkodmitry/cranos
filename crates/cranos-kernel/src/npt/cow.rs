use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering, fence};

use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::kernel_lib_npt_pass2_hotpath::{
    fmt_npt_cow_frame_align_err, fmt_npt_untracked_table_page_err,
};
use cranos_runtime::npt_plan::{PAGE_2M, PAGE_4K};
use cranos_runtime::page_change;
use cranos_runtime::page_copies::{BatchStep, PAGES, PageBatch, PageCopies, PageSet};

use super::bitmap::DemandRamBitmap;
use super::construct::{NptShootdown, NptTable};
use super::pages::{
    CopyRun, NO_MEMORY, NPT_ADDR_MASK, NPT_DIRTY, NPT_PRESENT, NPT_PS_HUGE, NPT_TABLE_FLAGS,
    NPT_USER, NPT_WRITABLE, NptPage, alloc_page_filled, coalesce_page_runs, copy_page_2m,
    copy_page_runs, copy_run_nt_unfenced, nt_store_fence,
};

struct CommitGuard<'a>(Option<&'a dyn NptShootdown>);

impl<'a> CommitGuard<'a> {
    fn enter(shootdown: Option<&'a dyn NptShootdown>) -> Self {
        if let Some(shootdown) = shootdown {
            shootdown.begin_commit();
        }
        Self(shootdown)
    }
}

impl Drop for CommitGuard<'_> {
    fn drop(&mut self) {
        if let Some(shootdown) = self.0 {
            shootdown.end_commit();
        }
    }
}

#[inline]
fn split_pde_4k_flags(pde: u64) -> u64 {
    let mut flags_4k = pde & (NPT_PRESENT | NPT_WRITABLE | NPT_USER | (1 << 3) | (1 << 4));
    if (pde & (1 << 12)) != 0 {
        flags_4k |= 1 << 7;
    }
    flags_4k
}

fn build_split_ro_pt(pde: u64) -> Result<Box<NptPage>, String> {
    let base_hpa = pde & 0x000F_FFFF_FFE0_0000;
    let flags_4k = split_pde_4k_flags(pde);
    alloc_page_filled(|slot| (base_hpa + (slot as u64) * PAGE_4K) | flags_4k)
}

fn iter_bitset_pages(bits: [u64; PAGES / 64], invert: bool) -> impl Iterator<Item = usize> {
    bits.into_iter().enumerate().flat_map(move |(wi, word)| {
        let mut w = if invert { !word } else { word };
        let base = wi * 64;
        core::iter::from_fn(move || {
            if w == 0 {
                return None;
            }
            let page = base + w.trailing_zeros() as usize;
            w &= w - 1;
            Some(page)
        })
    })
}

fn publish_cow_pde(
    entry: &mut u64,
    mem_table: &GuestMemTable,
    cow_shared: Option<&DemandRamBitmap>,
    chunk_idx: usize,
    dst_hpa: u64,
    mut flush_tlb: impl FnMut(),
) -> Option<u64> {
    let rw_entry = (dst_hpa & NPT_ADDR_MASK) | NPT_TABLE_FLAGS | NPT_PS_HUGE;
    // SAFETY: the entry stays where it is during the call. The processors of the guest read it.
    let old = page_change::replace(unsafe { AtomicU64::from_ptr(entry) }, rw_entry, || {
        flush_tlb();
        mem_table.set_chunk_hpa(chunk_idx, dst_hpa);
    });
    // Publish copied bytes, GuestMemTable HPA, and writable leaf before clearing CoW bit.
    fence(Ordering::SeqCst);
    if let Some(cbm) = cow_shared {
        cbm.clear_chunk_mapped(chunk_idx);
    }
    fence(Ordering::SeqCst);
    ((old & NPT_PRESENT) != 0 && (old & NPT_PS_HUGE) == 0).then_some(old & NPT_ADDR_MASK)
}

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
        match small.step_batch(piece, (offset >> 12) % PAGES) {
            // The processor used an old entry of its TLB.
            BatchStep::Nothing => {
                flush_tlb();
                Ok(true)
            }
            // The processors of the guest write into the private pages of this piece.
            BatchStep::Join => self.copy_piece(piece, gpa, alloc_frame, flush_tlb),
            BatchStep::Copy(batch) => {
                self.copy_batch_two_phase(piece, gpa, batch, alloc_frame)?;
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
        const MISSING_PAGE: &str = "internal NPT error: a shared page has no place";
        let is_mapped = self
            .cow_shared
            .as_ref()
            .is_some_and(|bm| piece < bm.chunk_count && bm.is_chunk_mapped(piece));
        if !is_mapped {
            return Ok(false);
        }
        // Allocate the private 2 MiB frame, copy all immutable shared pages, and resolve the PD
        // entry before pausing sibling vCPUs.
        let to = alloc_frame().ok_or_else(|| String::from(NO_MEMORY))?;
        if !to.is_multiple_of(PAGE_2M) {
            return Err(fmt_npt_cow_frame_align_err(to));
        }
        let pd_pa = self.ensure_pd_pa(gpa, None)?;
        self.copy_frames += 1;
        let remaining_private = if !self.mem_table.is_split(piece)
            && let Some(src_hpa) = self.cow_source_hpa(gpa)
        {
            unsafe {
                copy_page_2m(to, src_hpa);
            }
            None
        } else {
            for page in 0..PAGES {
                if self.mem_table.page_hpa(piece, page).is_none() {
                    return Err(String::from(MISSING_PAGE));
                }
            }
            let private_bits = self
                .small
                .as_ref()
                .and_then(|s| s.private().0.bits(piece))
                .copied()
                .unwrap_or([u64::MAX; PAGES / 64]);
            // Shared (non-private) pages remain read-only while we hold `&mut self`, so copy
            // them outside the shootdown pause window.
            unsafe {
                copy_page_runs(
                    iter_bitset_pages(private_bits, true).filter_map(|page| {
                        self.mem_table
                            .page_hpa(piece, page)
                            .map(|from| (from, to + page as u64 * PAGE_4K))
                    }),
                    64 * 1024,
                );
            }
            Some(private_bits)
        };
        let pd = self
            .pages
            .get_mut(&pd_pa)
            .ok_or_else(|| fmt_npt_untracked_table_page_err(pd_pa))?;
        let entry = &mut pd.0[((gpa >> 21) & 0x1FF) as usize];
        // Recycle old private 4 KiB slots before entering the pause window; `&mut self` ensures
        // no other caller can reuse them until after the shootdown commit finishes.
        let mem_table = &self.mem_table;
        if let Some(small) = self.small.as_mut() {
            small.joined(piece, |page| mem_table.page_hpa(piece, page));
        }
        let old_pt_pa = {
            let _commit = CommitGuard::enter(self.others_leave.as_deref());
            if let Some(private_bits) = remaining_private {
                unsafe {
                    copy_page_runs(
                        iter_bitset_pages(private_bits, false).filter_map(|page| {
                            self.mem_table
                                .page_hpa(piece, page)
                                .map(|from| (from, to + page as u64 * PAGE_4K))
                        }),
                        64 * 1024,
                    );
                }
            }
            self.cow_faults = self.cow_faults.saturating_add(1);
            publish_cow_pde(
                entry,
                &self.mem_table,
                self.cow_shared.as_deref(),
                piece,
                to,
                flush_tlb,
            )
        };
        if let Some(old_pt_pa) = old_pt_pa {
            self.pages.remove(&old_pt_pa);
        }
        Ok(true)
    }

    // Two-phase CoW for `BatchStep::Copy(batch)`: every page in `batch` is guaranteed read-only in
    // the shared snapshot, so frame allocation, split-PT preparation, `NptPageDir` updates, and
    // all page copies run BEFORE `begin_commit()`. Sibling vCPUs stall only for direct PTE/PDE
    // and `GuestMemTable` publication plus the memory fence.
    fn copy_batch_two_phase(
        &mut self,
        piece: usize,
        gpa: u64,
        batch: PageBatch,
        alloc_frame: impl FnOnce() -> Option<u64>,
    ) -> Result<(), String> {
        enum CommitTarget<'a> {
            SplitPde { pd_entry: &'a mut u64, pde_val: u64 },
            LeafPt(&'a mut NptPage),
        }

        const NO_TABLE: &str = "internal NPT error: no table of the copies";
        let count = batch.len();
        debug_assert!(count > 0 && count <= PageCopies::LONGEST);
        let start = gpa & !(PAGE_2M - 1);
        let i2 = ((gpa >> 21) & 511) as usize;
        // Phase 1 (fallible allocations, immutable RO copies, and `NptPageDir` lookups/inserts)
        // runs while sibling vCPUs keep executing.
        let pd_pa = self.ensure_pd_pa(start, None)?;
        let pde = self.page_mut(pd_pa)?[i2];
        let mut pending_pt = if (pde & NPT_PRESENT) != 0 && (pde & NPT_PS_HUGE) == 0 {
            None
        } else {
            Some(build_split_ro_pt(pde)?)
        };
        let mut pages_buf = [0usize; PageCopies::LONGEST];
        let mut n_pages = 0usize;
        batch.visit(|page| {
            pages_buf[n_pages] = page;
            n_pages += 1;
        });
        debug_assert_eq!(n_pages, count);
        let mut src_hpas = [0u64; PageCopies::LONGEST];
        for (dst_slot, &page) in src_hpas[..count].iter_mut().zip(&pages_buf[..count]) {
            *dst_slot = self
                .mem_table
                .page_hpa(piece, page)
                .ok_or("internal NPT error: a shared page has no place")?;
        }
        let mut dst_hpas = [0u64; PageCopies::LONGEST];
        let mut took_frame = false;
        let counted = || alloc_frame().inspect(|_| took_frame = true);
        let claimed = self.small.as_mut().ok_or(NO_TABLE)?.reserve_and_take_batch(
            piece,
            batch,
            counted,
            &mut dst_hpas[..count],
        );
        self.copy_frames += u64::from(took_frame);
        if !claimed || !(self.mem_table.is_split(piece) || self.mem_table.split_chunk(piece)) {
            return Err(String::from(NO_MEMORY));
        }
        // Live 4 KiB CoW faults keep small runs (< 64 KiB) cached for the immediately retried
        // guest write instruction, while larger sequential bursts stream non-temporally.
        unsafe {
            copy_page_runs(
                src_hpas[..count]
                    .iter()
                    .copied()
                    .zip(dst_hpas[..count].iter().copied()),
                64 * 1024,
            );
        }
        let target = if let Some(mut pt) = pending_pt.take() {
            for (&page, &to) in pages_buf[..count].iter().zip(&dst_hpas[..count]) {
                pt.0[page] = (to & NPT_ADDR_MASK) | NPT_TABLE_FLAGS;
            }
            let pt_pa = (&*pt as *const NptPage) as u64;
            // Invisible to sibling vCPUs until `pd[i2]` points to `pt_pa` inside the commit window.
            self.pages.insert(pt_pa, pt);
            let pd = self
                .pages
                .get_mut(&pd_pa)
                .ok_or_else(|| fmt_npt_untracked_table_page_err(pd_pa))?;
            CommitTarget::SplitPde {
                pd_entry: &mut pd.0[i2],
                pde_val: pt_pa | NPT_TABLE_FLAGS,
            }
        } else {
            let pt_pa = pde & NPT_ADDR_MASK;
            let pt = self
                .pages
                .get_mut(&pt_pa)
                .ok_or_else(|| fmt_npt_untracked_table_page_err(pt_pa))?;
            CommitTarget::LeafPt(pt)
        };
        // Phase 2: pause sibling vCPUs only for direct PTE/PDE publication + fence.
        {
            let _commit = CommitGuard::enter(self.others_leave.as_deref());
            match target {
                CommitTarget::SplitPde { pd_entry, pde_val } => {
                    *pd_entry = pde_val;
                }
                CommitTarget::LeafPt(pt) => {
                    for (&page, &to) in pages_buf[..count].iter().zip(&dst_hpas[..count]) {
                        pt.0[page] = (to & NPT_ADDR_MASK) | NPT_TABLE_FLAGS;
                    }
                }
            }
            for (&page, &to) in pages_buf[..count].iter().zip(&dst_hpas[..count]) {
                self.mem_table.set_page_hpa(piece, page, to);
            }
            fence(Ordering::SeqCst);
            self.cow_faults += 1;
        }
        Ok(())
    }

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

    /// Installs an already-copied private 2 MiB frame `dst_hpa` for the CoW chunk containing
    /// `gpa`. Returns `Ok(true)` when this caller won the CoW transition, or `Ok(false)` when
    /// another vCPU already upgraded or reclaimed the chunk (caller must free `dst_hpa`).
    pub fn commit_cow_frame(
        &mut self,
        gpa: u64,
        dst_hpa: u64,
        flush_tlb: impl FnMut(),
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
        let pd_pa = self.ensure_pd_pa(gpa, None)?;
        let pd = self
            .pages
            .get_mut(&pd_pa)
            .ok_or_else(|| fmt_npt_untracked_table_page_err(pd_pa))?;
        let entry = &mut pd.0[((gpa >> 21) & 0x1FF) as usize];
        let old_pt_pa = publish_cow_pde(
            entry,
            &self.mem_table,
            self.cow_shared.as_deref(),
            chunk_idx,
            dst_hpa,
            flush_tlb,
        );
        self.cow_faults = self.cow_faults.saturating_add(1);
        if let Some(old_pt_pa) = old_pt_pa {
            self.pages.remove(&old_pt_pa);
        }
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
        let Some(off) = self.ram.gpa_to_offset(gpa, 1) else {
            return Ok(false);
        };
        let chunk_idx = off >> 21;
        let pd_pa = self.ensure_pd_pa(gpa, None)?;
        self.copy_frames += 1;
        // `src_hpa` is an immutable read-only snapshot frame, so the 2 MiB copy and PD lookup run
        // before pausing sibling vCPUs for the atomic PDE/GuestMemTable swap.
        unsafe {
            copy_page_2m(dst_hpa, src_hpa);
        }
        let pd = self
            .pages
            .get_mut(&pd_pa)
            .ok_or_else(|| fmt_npt_untracked_table_page_err(pd_pa))?;
        let entry = &mut pd.0[((gpa >> 21) & 0x1FF) as usize];
        let old_pt_pa = {
            let _commit = CommitGuard::enter(self.others_leave.as_deref());
            self.cow_faults = self.cow_faults.saturating_add(1);
            publish_cow_pde(
                entry,
                &self.mem_table,
                self.cow_shared.as_deref(),
                chunk_idx,
                dst_hpa,
                flush_tlb,
            )
        };
        if let Some(old_pt_pa) = old_pt_pa {
            self.pages.remove(&old_pt_pa);
        }
        Ok(true)
    }
}
