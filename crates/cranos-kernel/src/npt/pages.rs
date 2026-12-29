use alloc::alloc::{Layout, alloc, alloc_zeroed, dealloc};
use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::kernel_lib_npt_pass2_hotpath::fmt_npt_invalid_page_alloc_err;
use cranos_runtime::npt_plan::{PAGE_2M, PAGE_4K};

pub(super) const NPT_PRESENT: u64 = 1 << 0;
pub(super) const NPT_WRITABLE: u64 = 1 << 1;
pub(super) const NPT_USER: u64 = 1 << 2;
pub(super) const NPT_DIRTY: u64 = 1 << 6;
pub(super) const NPT_PS_HUGE: u64 = 1 << 7;
pub(super) const NPT_TABLE_FLAGS: u64 = NPT_PRESENT | NPT_WRITABLE | NPT_USER;
pub(super) const NPT_ADDR_MASK: u64 = 0x000F_FFFF_FFFF_F000;
pub(super) const MAX_CANONICAL_GPA: u64 = 1u64 << 48;
pub(super) const MAX_DIFF_TABLE_PAGES: usize = 4096;
pub(super) const MAX_LIVE_TABLE_PAGES: usize = 4096;
pub(super) const NO_MEMORY: &str = "out of physical 2 MiB frames for CoW write fault";

#[repr(C, align(4096))]
pub(super) struct NptPage(pub(super) [u64; 512]);

#[inline]
pub(crate) unsafe fn zero_page_2m(hpa: u64) {
    #[cfg(not(test))]
    unsafe {
        crate::mem::zero_bytes_fast(hpa as *mut u8, PAGE_2M as usize);
    }
    #[cfg(test)]
    unsafe {
        core::ptr::write_bytes(hpa as *mut u8, 0, PAGE_2M as usize);
    }
}

#[inline]
pub(crate) unsafe fn copy_page_2m_unfenced(dst_hpa: u64, src_hpa: u64) {
    #[cfg(not(test))]
    unsafe {
        crate::mem::copy_bytes_fast_nt_unfenced(
            dst_hpa as *mut u8,
            src_hpa as *const u8,
            PAGE_2M as usize,
        );
    }
    #[cfg(test)]
    unsafe {
        core::ptr::copy_nonoverlapping(src_hpa as *const u8, dst_hpa as *mut u8, PAGE_2M as usize);
    }
}

#[inline]
pub(crate) fn nt_store_fence() {
    #[cfg(not(test))]
    crate::mem::nt_store_fence();
}

#[inline]
pub(crate) unsafe fn copy_page_2m(dst_hpa: u64, src_hpa: u64) {
    #[cfg(not(test))]
    unsafe {
        crate::mem::copy_bytes_fast_nt(dst_hpa as *mut u8, src_hpa as *const u8, PAGE_2M as usize);
    }
    #[cfg(test)]
    unsafe {
        core::ptr::copy_nonoverlapping(src_hpa as *const u8, dst_hpa as *mut u8, PAGE_2M as usize);
    }
}

#[inline]
unsafe fn copy_run_bytes(src: u64, dst: u64, len: usize, nt_threshold: usize) {
    #[cfg(not(test))]
    if len >= nt_threshold {
        unsafe {
            crate::mem::copy_bytes_fast_nt(dst as *mut u8, src as *const u8, len);
        }
        return;
    }
    let _ = nt_threshold;
    unsafe {
        core::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len);
    }
}

#[inline]
unsafe fn copy_run_bytes_nt_unfenced(src: u64, dst: u64, len: usize) {
    #[cfg(not(test))]
    unsafe {
        crate::mem::copy_bytes_fast_nt_unfenced(dst as *mut u8, src as *const u8, len);
    }
    #[cfg(test)]
    unsafe {
        core::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len);
    }
}

pub(super) fn alloc_page_filled(
    mut fill: impl FnMut(usize) -> u64,
) -> Result<Box<NptPage>, String> {
    let layout = Layout::new::<NptPage>();
    let ptr = unsafe { alloc(layout) as *mut NptPage };
    if ptr.is_null() {
        return Err(String::from("out of memory allocating 4 KiB NPT page"));
    }
    let pa = ptr as u64;
    if !pa.is_multiple_of(PAGE_4K) || (pa & !NPT_ADDR_MASK) != 0 {
        unsafe { dealloc(ptr as *mut u8, layout) };
        return Err(fmt_npt_invalid_page_alloc_err(pa));
    }
    unsafe {
        let entries = core::ptr::addr_of_mut!((*ptr).0).cast::<u64>();
        for slot in 0..512 {
            entries.add(slot).write(fill(slot));
        }
        Ok(Box::from_raw(ptr))
    }
}

pub(super) fn alloc_zeroed_page() -> Result<Box<NptPage>, String> {
    let layout = Layout::new::<NptPage>();
    let ptr = unsafe { alloc_zeroed(layout) as *mut NptPage };
    if ptr.is_null() {
        return Err(String::from("out of memory allocating 4 KiB NPT page"));
    }
    let pa = ptr as u64;
    if !pa.is_multiple_of(PAGE_4K) || (pa & !NPT_ADDR_MASK) != 0 {
        // Reconstruct Box so allocation is freed before returning error.
        let _ = unsafe { Box::from_raw(ptr) };
        return Err(fmt_npt_invalid_page_alloc_err(pa));
    }
    Ok(unsafe { Box::from_raw(ptr) })
}

pub(super) fn copy_page(
    table: &GuestMemTable,
    piece: usize,
    page: usize,
    to: u64,
) -> Result<(), String> {
    let from = table
        .page_hpa(piece, page)
        .ok_or("internal NPT error: a shared page has no place")?;
    unsafe { core::ptr::copy_nonoverlapping(from as *const u8, to as *mut u8, PAGE_4K as usize) };
    Ok(())
}

// Flat sorted directory of owned 4 KiB NPT hierarchy pages keyed by physical address.
// Eliminates tree internal-node allocations and pointer chasing on
// `VMEXIT_NPF`, CoW faults, and `dynamic_hpa` walks.
pub(super) struct NptPageDir(Vec<(u64, Box<NptPage>)>);

impl NptPageDir {
    pub(super) fn with_capacity(cap: usize) -> Self {
        Self(Vec::with_capacity(cap))
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.0.len()
    }

    #[inline]
    pub(super) fn get(&self, pa: &u64) -> Option<&NptPage> {
        let idx = self.0.binary_search_by_key(pa, |&(k, _)| k).ok()?;
        Some(&self.0[idx].1)
    }

    #[inline]
    pub(super) fn get_mut(&mut self, pa: &u64) -> Option<&mut NptPage> {
        let idx = self.0.binary_search_by_key(pa, |&(k, _)| k).ok()?;
        Some(&mut self.0[idx].1)
    }

    pub(super) fn insert(&mut self, pa: u64, page: Box<NptPage>) {
        match self.0.binary_search_by_key(&pa, |&(k, _)| k) {
            Ok(idx) => self.0[idx].1 = page,
            Err(idx) => self.0.insert(idx, (pa, page)),
        }
    }

    pub(super) fn remove(&mut self, pa: &u64) -> Option<Box<NptPage>> {
        let idx = self.0.binary_search_by_key(pa, |&(k, _)| k).ok()?;
        Some(self.0.remove(idx).1)
    }

    pub(super) fn extend_and_sort(&mut self, more: Vec<(u64, Box<NptPage>)>) {
        if more.is_empty() {
            return;
        }
        self.0.extend(more);
        self.0.sort_unstable_by_key(|&(pa, _)| pa);
    }
}

// Copies a sequence of `(src_pa, dst_pa)` 4 KiB page pairs, coalescing consecutive
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopyRun {
    pub src: u64,
    pub dst: u64,
    pub len: usize,
}

#[inline]
pub unsafe fn copy_run_nt_unfenced(run: CopyRun) {
    unsafe {
        copy_run_bytes_nt_unfenced(run.src, run.dst, run.len);
    }
}

// Coalesces contiguous `(src, dst)` 4 KiB page pairs into wide `CopyRun`s.
#[inline]
pub(super) fn coalesce_page_runs(
    pairs: impl Iterator<Item = (u64, u64)>,
    mut emit: impl FnMut(CopyRun),
) {
    let mut run_src = 0u64;
    let mut run_dst = 0u64;
    let mut run_len = 0usize;
    for (src, dst) in pairs {
        if run_len != 0
            && src == run_src.wrapping_add(run_len as u64)
            && dst == run_dst.wrapping_add(run_len as u64)
        {
            run_len += PAGE_4K as usize;
        } else {
            if run_len != 0 {
                emit(CopyRun {
                    src: run_src,
                    dst: run_dst,
                    len: run_len,
                });
            }
            run_src = src;
            run_dst = dst;
            run_len = PAGE_4K as usize;
        }
    }
    if run_len != 0 {
        emit(CopyRun {
            src: run_src,
            dst: run_dst,
            len: run_len,
        });
    }
}

#[inline]
pub(super) unsafe fn copy_page_runs(pairs: impl Iterator<Item = (u64, u64)>, nt_threshold: usize) {
    coalesce_page_runs(pairs, |run| unsafe {
        copy_run_bytes(run.src, run.dst, run.len, nt_threshold);
    });
}
