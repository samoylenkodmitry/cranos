use alloc::string::String;

use cranos_runtime::kernel_lib_npt_pass2_hotpath::{
    fmt_npt_cow_frame_align_err, fmt_npt_untracked_table_page_err,
};
use cranos_runtime::npt_plan::PAGE_2M;

use super::super::construct::NptTable;
use super::super::pages::copy_page_2m;
use super::helpers::{CommitGuard, publish_cow_pde};

impl NptTable {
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
