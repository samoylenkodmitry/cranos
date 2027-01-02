use alloc::string::String;

use crate::mem;
use crate::nvgpu::falcon::fill_libos_log_ptes;
use crate::nvgpu::mmio::{flush_dma_range, libos_id8};
use crate::nvgpu::types::{
    GSP_PAGE_SIZE, LIBOS_MEMORY_REGION_CONTIGUOUS, LIBOS_MEMORY_REGION_LOC_SYSMEM,
    LibosMemoryRegionInitArg,
};

pub(super) struct StagedLibosLogs {
    pub(super) libos_args_phys: u64,
    pub(super) loginit_phys: u64,
    pub(super) logintr_phys: u64,
    pub(super) logrm_phys: u64,
}

pub(super) fn stage_libos_logs(rm_args_phys: u64) -> Result<StagedLibosLogs, String> {
    // 8. Allocate LIBOS2 log buffers (with PTE arrays) and libos_args page.
    let log_sz = 0x1_0000usize;
    let loginit_phys = mem::alloc_dma_zeroed(log_sz, GSP_PAGE_SIZE)
        .ok_or_else(|| String::from("alloc loginit DMA failed"))?;
    let logintr_phys = mem::alloc_dma_zeroed(log_sz, GSP_PAGE_SIZE)
        .ok_or_else(|| String::from("alloc logintr DMA failed"))?;
    let logrm_phys = mem::alloc_dma_zeroed(log_sz, GSP_PAGE_SIZE)
        .ok_or_else(|| String::from("alloc logrm DMA failed"))?;
    fill_libos_log_ptes(loginit_phys, log_sz);
    fill_libos_log_ptes(logintr_phys, log_sz);
    fill_libos_log_ptes(logrm_phys, log_sz);

    let libos_args_phys = mem::alloc_dma_zeroed(GSP_PAGE_SIZE, GSP_PAGE_SIZE)
        .ok_or_else(|| String::from("alloc libos_args DMA failed"))?;
    let entries = [
        LibosMemoryRegionInitArg {
            id8: libos_id8("LOGINIT"),
            pa: loginit_phys,
            size: log_sz as u64,
            kind: LIBOS_MEMORY_REGION_CONTIGUOUS,
            loc: LIBOS_MEMORY_REGION_LOC_SYSMEM,
            pad: [0; 6],
        },
        LibosMemoryRegionInitArg {
            id8: libos_id8("LOGINTR"),
            pa: logintr_phys,
            size: log_sz as u64,
            kind: LIBOS_MEMORY_REGION_CONTIGUOUS,
            loc: LIBOS_MEMORY_REGION_LOC_SYSMEM,
            pad: [0; 6],
        },
        LibosMemoryRegionInitArg {
            id8: libos_id8("LOGRM"),
            pa: logrm_phys,
            size: log_sz as u64,
            kind: LIBOS_MEMORY_REGION_CONTIGUOUS,
            loc: LIBOS_MEMORY_REGION_LOC_SYSMEM,
            pad: [0; 6],
        },
        LibosMemoryRegionInitArg {
            id8: libos_id8("RMARGS"),
            pa: rm_args_phys,
            size: GSP_PAGE_SIZE as u64,
            kind: LIBOS_MEMORY_REGION_CONTIGUOUS,
            loc: LIBOS_MEMORY_REGION_LOC_SYSMEM,
            pad: [0; 6],
        },
    ];
    unsafe {
        core::ptr::copy_nonoverlapping(
            entries.as_ptr(),
            libos_args_phys as *mut LibosMemoryRegionInitArg,
            entries.len(),
        );
    }
    flush_dma_range(libos_args_phys, GSP_PAGE_SIZE);

    Ok(StagedLibosLogs {
        libos_args_phys,
        loginit_phys,
        logintr_phys,
        logrm_phys,
    })
}
