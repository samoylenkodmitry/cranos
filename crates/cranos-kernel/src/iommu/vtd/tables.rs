use core::ptr::write_volatile;
use core::sync::atomic::{Ordering, fence};

use cranos_x86::iommu::{
    DRIVER_DMA_IOVA_BASE, MAX_DRIVER_IOPT_PT_PAGES, PAGE_SIZE_4K, VtdDriverUnitConfig,
    vtd_slpt_branch, vtd_slpt_leaf_4k,
};

use crate::mem;

pub(in super::super) struct VtdTables {
    pub(in super::super) root_pa: u64,
    pub(in super::super) pt_ctx_pa: u64,
    pub(in super::super) drv_ctx_pa: u64,
    pub(in super::super) io_pml4_pa: u64,
    pub(in super::super) io_pdpt_pa: u64,
    pub(in super::super) io_pd_pa: u64,
    pub(in super::super) io_driver_pts: [u64; MAX_DRIVER_IOPT_PT_PAGES],
    pub(in super::super) probe_mapped_pa: u64,
    pub(in super::super) probe_canary_pa: u64,
}

static mut VTD_TABLES: Option<VtdTables> = None;

pub(in super::super) fn get_or_alloc_vtd_tables() -> Result<&'static VtdTables, &'static str> {
    let slot = core::ptr::addr_of_mut!(VTD_TABLES);
    if let Some(t) = unsafe { (*slot).as_ref() } {
        return Ok(t);
    }
    let root_pa = mem::alloc_dma_zeroed(4096, 4096).ok_or("alloc Intel VT-d root table failed")?;
    let pt_ctx_pa = mem::alloc_dma_zeroed(4096, 4096)
        .ok_or("alloc Intel VT-d passthrough context table failed")?;
    let drv_ctx_pa =
        mem::alloc_dma_zeroed(4096, 4096).ok_or("alloc Intel VT-d driver context table failed")?;
    let io_pml4_pa =
        mem::alloc_dma_zeroed(4096, 4096).ok_or("alloc Intel VT-d SLPT PML4 failed")?;
    let io_pdpt_pa =
        mem::alloc_dma_zeroed(4096, 4096).ok_or("alloc Intel VT-d SLPT PDPT failed")?;
    let io_pd_pa = mem::alloc_dma_zeroed(4096, 4096).ok_or("alloc Intel VT-d SLPT PD failed")?;
    let mut io_driver_pts = [0u64; MAX_DRIVER_IOPT_PT_PAGES];
    for pt in &mut io_driver_pts {
        *pt = mem::alloc_dma_zeroed(4096, 4096).ok_or("alloc Intel VT-d 4 KiB SLPT PT failed")?;
    }
    let probe_mapped_pa =
        mem::alloc_dma_zeroed(4096, 4096).ok_or("alloc Intel VT-d probe mapped DMA page failed")?;
    let probe_canary_pa =
        mem::alloc_dma_zeroed(4096, 4096).ok_or("alloc Intel VT-d probe canary DMA page failed")?;
    unsafe {
        *slot = Some(VtdTables {
            root_pa,
            pt_ctx_pa,
            drv_ctx_pa,
            io_pml4_pa,
            io_pdpt_pa,
            io_pd_pa,
            io_driver_pts,
            probe_mapped_pa,
            probe_canary_pa,
        });
        Ok((*slot).as_ref().unwrap())
    }
}

#[inline]
pub(super) unsafe fn clflush_page_if_needed(pa: u64, coherent: bool) {
    if coherent {
        return;
    }
    let mut off = 0u64;
    while off < 4096 {
        unsafe {
            core::arch::asm!(
                "clflush [{}]",
                in(reg) (pa + off),
                options(nostack, preserves_flags)
            );
        }
        off += 64;
    }
    unsafe {
        core::arch::asm!("mfence", options(nostack, preserves_flags));
    }
}

#[inline]
pub(super) unsafe fn write_vtd_pair(base_pa: u64, index: usize, entry: [u64; 2]) {
    let ptr = (base_pa + (index as u64) * 16) as *mut u64;
    unsafe {
        write_volatile(ptr, entry[0]);
        write_volatile(ptr.add(1), entry[1]);
    }
}

pub(super) unsafe fn zero_vtd_slpt(tables: &VtdTables, coherent: bool) {
    unsafe {
        core::ptr::write_bytes(tables.io_pml4_pa as *mut u8, 0, 4096);
        core::ptr::write_bytes(tables.io_pdpt_pa as *mut u8, 0, 4096);
        core::ptr::write_bytes(tables.io_pd_pa as *mut u8, 0, 4096);
        clflush_page_if_needed(tables.io_pml4_pa, coherent);
        clflush_page_if_needed(tables.io_pdpt_pa, coherent);
        clflush_page_if_needed(tables.io_pd_pa, coherent);
        for &pt_pa in &tables.io_driver_pts {
            core::ptr::write_bytes(pt_pa as *mut u8, 0, 4096);
            clflush_page_if_needed(pt_pa, coherent);
        }
    }
    fence(Ordering::SeqCst);
}

pub(super) unsafe fn build_vtd_slpt_4kib(
    tables: &VtdTables,
    cfg: &VtdDriverUnitConfig,
    dma_hpa: u64,
    size_bytes: usize,
) {
    let pages = size_bytes >> 12;
    unsafe {
        zero_vtd_slpt(tables, cfg.coherent);
        if pages == 0 {
            return;
        }
        if cfg.slpt_levels == 4 {
            write_volatile(
                tables.io_pml4_pa as *mut u64,
                vtd_slpt_branch(tables.io_pdpt_pa),
            );
            clflush_page_if_needed(tables.io_pml4_pa, cfg.coherent);
        }
        write_volatile(
            tables.io_pdpt_pa as *mut u64,
            vtd_slpt_branch(tables.io_pd_pa),
        );
        clflush_page_if_needed(tables.io_pdpt_pa, cfg.coherent);
        let mut pt_enabled = [false; MAX_DRIVER_IOPT_PT_PAGES];
        for i in 0..pages {
            let iova = DRIVER_DMA_IOVA_BASE + (i as u64) * (PAGE_SIZE_4K as u64);
            let pd_slot = ((iova >> 21) & 0x1FF) as usize;
            let pt_slot = ((iova >> 12) & 0x1FF) as usize;
            if pd_slot >= MAX_DRIVER_IOPT_PT_PAGES {
                break;
            }
            let pt_pa = tables.io_driver_pts[pd_slot];
            if !pt_enabled[pd_slot] {
                write_volatile(
                    (tables.io_pd_pa as *mut u64).add(pd_slot),
                    vtd_slpt_branch(pt_pa),
                );
                pt_enabled[pd_slot] = true;
            }
            let hpa = dma_hpa + (i as u64) * (PAGE_SIZE_4K as u64);
            write_volatile((pt_pa as *mut u64).add(pt_slot), vtd_slpt_leaf_4k(hpa));
        }
        clflush_page_if_needed(tables.io_pd_pa, cfg.coherent);
        for (idx, enabled) in pt_enabled.iter().enumerate() {
            if *enabled {
                clflush_page_if_needed(tables.io_driver_pts[idx], cfg.coherent);
            }
        }
    }
    fence(Ordering::SeqCst);
}
