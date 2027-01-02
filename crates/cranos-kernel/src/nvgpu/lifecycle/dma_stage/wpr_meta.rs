use alloc::string::String;
use core::ptr::write_volatile;

use crate::mem;
use crate::nvgpu::mmio::flush_dma_range;
use crate::nvgpu::types::{
    GSP_FW_WPR_META_MAGIC, GSP_FW_WPR_META_REVISION, GSP_PAGE_SIZE, GspFwWprMeta, WprLayout,
};

use super::firmware::StagedFirmware;

pub(super) fn stage_wpr_meta(layout: &WprLayout, fw: &StagedFirmware) -> Result<u64, String> {
    // 9. Populate GspFwWprMeta (256 bytes).
    let wpr_meta_phys = mem::alloc_dma_zeroed(GSP_PAGE_SIZE, GSP_PAGE_SIZE)
        .ok_or_else(|| String::from("alloc wpr_meta DMA failed"))?;
    let wpr_meta = GspFwWprMeta {
        magic: GSP_FW_WPR_META_MAGIC,
        revision: GSP_FW_WPR_META_REVISION,
        sysmem_addr_of_radix3_elf: fw.radix3_phys,
        size_of_radix3_elf: layout.elf_size,
        sysmem_addr_of_bootloader: fw.bl_dma_phys,
        size_of_bootloader: layout.boot_size,
        bootloader_code_offset: fw.monitor_code_off,
        bootloader_data_offset: fw.monitor_data_off,
        bootloader_manifest_offset: fw.manifest_off,
        sysmem_addr_of_signature: fw.sig_dma_phys,
        size_of_signature: fw.fwsig_len as u64,
        gsp_fw_rsvd_start: layout.non_wpr_addr,
        non_wpr_heap_offset: layout.non_wpr_addr,
        non_wpr_heap_size: layout.non_wpr_size,
        gsp_fw_wpr_start: layout.wpr2_addr,
        gsp_fw_heap_offset: layout.heap_addr,
        gsp_fw_heap_size: layout.heap_size,
        gsp_fw_offset: layout.elf_addr,
        boot_bin_offset: layout.boot_addr,
        frts_offset: layout.frts_addr,
        frts_size: layout.frts_size,
        gsp_fw_wpr_end: layout.wpr2_end,
        fb_size: layout.fb_size,
        vga_workspace_offset: layout.vga_addr,
        vga_workspace_size: layout.vga_size,
        boot_count: 0,
        partition_rpc_addr: 0,
        partition_rpc_req_off: 0,
        partition_rpc_rep_off: 0,
        elf_code_offset: 0,
        elf_data_offset: 0,
        elf_code_size: 0,
        elf_data_size: 0,
        ls_ucode_version: 0,
        gsp_fw_heap_vf_partition_count: 0,
        flags: 0,
        padding: [0; 2],
        pmu_reserved_size: 0,
        verified: 0,
    };
    unsafe {
        write_volatile(wpr_meta_phys as *mut GspFwWprMeta, wpr_meta);
    }
    flush_dma_range(wpr_meta_phys, GSP_PAGE_SIZE);
    Ok(wpr_meta_phys)
}
