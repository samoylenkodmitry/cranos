use alloc::format;
use alloc::string::String;
use core::ptr::write_volatile;

use crate::mem;

use super::super::mmio::{align_up_u64, flush_dma_range, vga_workspace_addr};
use super::super::types::{
    GSP_FW_HEAP_MIN_LIBOS2, GSP_FW_HEAP_PARAM_BASE_RM_SIZE_TU10X,
    GSP_FW_HEAP_PARAM_CLIENT_ALLOC_SIZE, GSP_FW_HEAP_PARAM_OS_SIZE_LIBOS2,
    GSP_FW_HEAP_PARAM_SIZE_PER_GB_FB, GSP_PAGE_SIZE, GspFwWprMeta, WprLayout, align_down_u64,
};

pub(in crate::nvgpu) fn build_radix3_for_image(img: &[u8]) -> Result<u64, String> {
    let img_pages = img.len().div_ceil(GSP_PAGE_SIZE);
    let lvl2_pages = (img_pages * 8).div_ceil(GSP_PAGE_SIZE);
    let lvl1_pages = 1usize;
    let lvl0_pages = 1usize;
    if lvl2_pages > 512 {
        return Err(format!(
            "GSP image too large for radix3 ({} pages)",
            img_pages
        ));
    }

    let total_pages = lvl0_pages + lvl1_pages + lvl2_pages + img_pages;
    let total_bytes = total_pages * GSP_PAGE_SIZE;
    let base_phys = mem::alloc_dma_zeroed(total_bytes, GSP_PAGE_SIZE).ok_or_else(|| {
        format!(
            "failed to alloc {} MiB DMA for GSP radix3",
            total_bytes >> 20
        )
    })?;

    let lvl0_phys = base_phys;
    let lvl1_phys = base_phys + GSP_PAGE_SIZE as u64;
    let lvl2_phys = base_phys + 2 * GSP_PAGE_SIZE as u64;
    let img_phys = base_phys + (2 + lvl2_pages) as u64 * GSP_PAGE_SIZE as u64;

    unsafe {
        *(lvl0_phys as *mut u64) = lvl1_phys;
        let l1 = core::slice::from_raw_parts_mut(lvl1_phys as *mut u64, lvl2_pages);
        for (i, slot) in l1.iter_mut().enumerate() {
            *slot = lvl2_phys + (i as u64) * GSP_PAGE_SIZE as u64;
        }
        let l2 = core::slice::from_raw_parts_mut(lvl2_phys as *mut u64, img_pages);
        for (i, slot) in l2.iter_mut().enumerate() {
            *slot = img_phys + (i as u64) * GSP_PAGE_SIZE as u64;
        }
        core::ptr::copy_nonoverlapping(img.as_ptr(), img_phys as *mut u8, img.len());
    }
    flush_dma_range(base_phys, total_bytes);
    Ok(lvl0_phys)
}

pub(in crate::nvgpu) fn compute_wpr_layout(
    bar0: u64,
    fb_size: u64,
    boot_sz: u64,
    elf_sz: u64,
) -> WprLayout {
    let vga_addr = vga_workspace_addr(bar0, fb_size);
    let vga_size = fb_size - vga_addr;
    let wpr2_end = align_down_u64(vga_addr, 0x2_0000);
    let frts_size = 0x10_0000u64;
    let frts_addr = wpr2_end - frts_size;
    let boot_addr = align_down_u64(frts_addr - boot_sz, 0x1000);
    let elf_addr = align_down_u64(boot_addr - elf_sz, 0x1_0000);

    let fb_gb = fb_size.div_ceil(1u64 << 30);
    let raw_heap = GSP_FW_HEAP_PARAM_OS_SIZE_LIBOS2
        + GSP_FW_HEAP_PARAM_BASE_RM_SIZE_TU10X
        + align_up_u64(GSP_FW_HEAP_PARAM_SIZE_PER_GB_FB * fb_gb, 1 << 20)
        + align_up_u64(GSP_FW_HEAP_PARAM_CLIENT_ALLOC_SIZE, 1 << 20);
    let want_heap = raw_heap.max(GSP_FW_HEAP_MIN_LIBOS2);
    let heap_addr = align_down_u64(elf_addr - want_heap, 0x10_0000);
    let heap_size = align_down_u64(elf_addr - heap_addr, 0x10_0000);

    let wpr2_addr = align_down_u64(
        heap_addr - core::mem::size_of::<GspFwWprMeta>() as u64,
        0x10_0000,
    );
    let non_wpr_size = 0x10_0000u64;
    let non_wpr_addr = wpr2_addr - non_wpr_size;

    WprLayout {
        fb_size,
        vga_addr,
        vga_size,
        frts_addr,
        frts_size,
        boot_addr,
        boot_size: boot_sz,
        elf_addr,
        elf_size: elf_sz,
        heap_addr,
        heap_size,
        wpr2_addr,
        wpr2_end,
        non_wpr_addr,
        non_wpr_size,
    }
}

pub(in crate::nvgpu) fn fill_libos_log_ptes(phys: u64, size: usize) {
    let pages = size / GSP_PAGE_SIZE;
    unsafe {
        write_volatile(phys as *mut u64, 0);
        let ptes = core::slice::from_raw_parts_mut((phys + 8) as *mut u64, pages);
        for (i, slot) in ptes.iter_mut().enumerate() {
            *slot = phys + (i as u64) * GSP_PAGE_SIZE as u64;
        }
    }
    flush_dma_range(phys, GSP_PAGE_SIZE);
}
